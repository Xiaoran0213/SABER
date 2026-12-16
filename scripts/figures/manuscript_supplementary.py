"""Render supplementary figures S1–S12 from the distributed panel measurements."""

import matplotlib as mpl

mpl.use("Agg")
from matplotlib.patches import Ellipse, Patch
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from style import color_for, dataset_label, figures_root, get_plt, manuscript_source, method_label

plt = get_plt()
source = manuscript_source() / "Supplementary"
destination = figures_root() / "manuscript" / "Supplementary"
(destination / "SVG").mkdir(parents=True, exist_ok=True)
datasets = ["Derks_2022", "Specht_2019", "Huffman_2023_melanoma_HEK", "Woo_2021"]
ERR = dict(lw=0.6, ecolor="#333333", capsize=1.4, capthick=0.6)
FULL_W = 7.2
mm = 1 / 25.4
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.titleweight": "normal",
        "axes.axisbelow": True,
        "hatch.linewidth": 0.65,
    }
)
aliases = {
    "SABER no PLM": "no-PLM",
    "Fused": "SABER, fused prior",
    "Permuted": "Fused, gene rows permuted",
}


def color(name):
    return {
        "no-PLM": color_for("SABER no PLM"),
        "Fused": "#003A5D",
        "Permuted": "#A9CBE3",
        "Observed": "#565D64",
    }.get(name, color_for(name))


def read_panel(number):
    return pd.read_csv(source / f"FigS{number:02d}.csv")


def save(fig, number):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        if number not in (2, 4):
            ax.grid(False, axis="x")
    legends = [ax.get_legend() for ax in fig.axes] + list(fig.legends)
    for legend in legends:
        if legend:
            for text in legend.get_texts():
                text.set_text(aliases.get(text.get_text(), text.get_text()))
    for folder, ext in ((destination, "pdf"), (destination / "SVG", "svg")):
        fig.savefig(
            folder / f"FigS{number:02d}.{ext}",
            bbox_inches="tight",
            pad_inches=1.15 * mm,
            dpi=300,
            facecolor="white",
        )
    plt.close(fig)


def letter(ax, s, x=-0.10, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def top_legend(ax, handles=None, labels=None, ncol=6, y=1.02):
    kw = dict(
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        handlelength=1.2,
        columnspacing=1.0,
        borderaxespad=0.2,
    )
    if handles is not None:
        ax.legend(handles, labels, **kw)
    else:
        ax.legend(**kw)


def grouped_bar(
    ax, summ, methods, groups=datasets, group_col="dataset", label_fn=dataset_label, hatch=None
):
    n = len(methods)
    w = 0.8 / n
    offs = (np.arange(n) - (n - 1) / 2) * w
    for i, m in enumerate(methods):
        r = summ[summ.method_label == m].set_index(group_col).reindex(groups)
        ax.bar(
            np.arange(len(groups)) + offs[i],
            r["mean"],
            width=w * 0.9,
            yerr=r["sd"],
            color=color_for(m),
            edgecolor="white",
            linewidth=0.3,
            label=m,
            hatch=(hatch or {}).get(m),
            error_kw=ERR,
        )
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([label_fn(g) for g in groups])
    return offs


def fig_S1():
    df = read_panel(1)
    methods = ["SABER", "SABER no PLM"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3), sharey=True)
    for k, (ax, frac) in enumerate(zip(axes, (0.5, 0.8))):
        summ = df[df.missing_fraction == frac]
        grouped_bar(ax, summ, methods)
        ax.set_title(f"{int(frac * 100)}% injected missingness", pad=3)
        if k == 0:
            ax.set_ylabel("Per-protein Pearson r")
        letter(ax, "ab"[k], x=-0.12 if k == 0 else -0.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    for ax in fig.axes:
        ax.tick_params(axis="both", labelsize=7.1)
    save(fig, 1)


def missing_grid():
    df = read_panel(2).rename(columns={"target_mnar_share": "mnar_share"})

    def matrix(col):
        return df.pivot(index="missing_fraction", columns="mnar_share", values=col)

    s = matrix("saber")
    values = [s, s - matrix("cell_mean"), s - matrix("noplm")]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.25))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.19, top=0.86, wspace=0.60)
    for i, (ax, value, title, cmap) in enumerate(
        zip(
            axes,
            values,
            ["SABER Pearson", "SABER minus cell mean", "SABER minus no-PLM"],
            ["viridis", "Reds", "RdBu_r"],
        )
    ):
        lim = value.abs().to_numpy().max()
        im = ax.pcolormesh(
            value.to_numpy(),
            cmap=cmap,
            vmin=-lim if i == 2 else value.min().min(),
            vmax=lim,
            edgecolors="face",
            linewidth=0,
            antialiased=False,
        )
        ax.grid(False)
        ax.set_xticks(np.arange(len(value.columns)) + 0.5, [f"{v:.0%}"[:-1] for v in value.columns])
        ax.set_yticks(np.arange(len(value.index)) + 0.5, [f"{v:.0%}"[:-1] for v in value.index])
        ax.tick_params(length=1.8, pad=2, labelsize=6.7)
        ax.set_xlabel("Target MNAR share (%)")
        if i == 0:
            ax.set_ylabel("Injected missingness (%)")
        ax.set_title(title, pad=5)
        for (row, col), v in np.ndenumerate(value.to_numpy()):
            r, g, b, _ = im.cmap(im.norm(v))
            label = f"{v:.2f}"
            if label == "-0.00":
                label = "0.00"
            ax.text(
                col + 0.5,
                row + 0.5,
                label,
                ha="center",
                va="center",
                fontsize=5.55,
                color="white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.52 else "#151515",
            )
        cb = fig.colorbar(im, ax=ax, fraction=0.047, pad=0.045)
        cb.locator = MaxNLocator(nbins=4)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=5.8, length=1.8, pad=1.5)
        letter(ax, "abc"[i], x=-0.20)
    save(fig, 2)


def expansion_lines(n):
    methods = (
        ["SABER", "SABER no PLM", "PLM-kNN", "PLM-ridge"] if n == 3 else ["SABER", "SABER no PLM"]
    )
    names = datasets[:3] if n == 3 else datasets[:2]
    summary = read_panel(n)
    fig, axes = plt.subplots(1, len(names), figsize=(7.2 if n == 3 else 4.8, 2.13))
    for i, (ax, ds) in enumerate(zip(axes, names)):
        for method in methods:
            d = summary[(summary.dataset == ds) & (summary.method == method)].sort_values(
                "fraction"
            )
            ax.errorbar(
                d.fraction * 100,
                d["mean"],
                yerr=d["std"] if n == 5 else None,
                marker="o",
                ms=3,
                lw=1.15,
                ls="--" if method == "SABER no PLM" else "-",
                color=color(method),
                capsize=1.5,
                elinewidth=0.65,
                label=aliases.get(method, method),
            )
        ax.axhline(0, color="#b9b9b9", lw=0.5)
        ax.set_xticks([5, 10, 20, 40] if n == 3 else [50, 80, 90])
        ax.tick_params(labelsize=7.0)
        ax.set_xlabel("Proteins held out (%)")
        ax.set_title(dataset_label(ds), pad=3)
        if i == 0:
            ax.set_ylabel("Per-protein Pearson r")
        letter(ax, "abc"[i], x=-0.18)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=len(methods),
    )
    fig.tight_layout(w_pad=1.1)
    save(fig, n)


def liver_overview():
    groups = read_panel(4).zone
    counts = [groups.eq(zone).sum() for zone in ("CV", "Other", "PV")]
    with np.load(source / "FigS04_abundance.npz") as archive:
        z = archive["z"]
    assert z.shape == (607, sum(counts))
    fig, (arrow, ax) = plt.subplots(
        1, 2, figsize=(6.05, 3.15), gridspec_kw={"width_ratios": [0.057, 1], "wspace": 0.035}
    )
    fig.subplots_adjust(left=0.018, right=0.93, bottom=0.065, top=0.93)
    arrow.axis("off")
    arrow.annotate(
        "",
        xy=(0.5, 0.025),
        xytext=(0.5, 0.975),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "#40454a"},
    )
    for y, label, c in [(1, "CV", "#ad3a34"), (0, "PV", "#286b97")]:
        arrow.text(
            0.5,
            y,
            label,
            ha="center",
            va="center",
            weight="normal",
            fontsize=8,
            color=c,
            transform=arrow.transAxes,
        )
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("#CFCBCB")
    ax.grid(False)
    im = ax.imshow(z, aspect="auto", cmap=cmap, vmin=-2, vmax=2, interpolation="none")
    bounds = np.cumsum([0, *counts])
    for v in bounds[1:-1]:
        ax.axvline(v - 0.5, color="white", lw=0.7)
    for i, label in enumerate(["CV-zone", "Non-zonated", "PV-zone"]):
        ax.text(
            (bounds[i] + bounds[i + 1]) / (2 * len(groups)),
            1.017,
            label,
            ha="center",
            va="bottom",
            transform=ax.transAxes,
            color=["#ad3a34", "#373737", "#286b97"][i],
            fontsize=7.25,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, ticks=[-2, -1, 0, 1, 2])
    cb.set_label("Protein abundance (z score)")
    save(fig, 4)


def cell_embedding():
    m = read_panel(6)
    disp = {"scProtein": "scPROTEIN"}
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for ds, g in m.groupby("dataset"):
        cx, cy = g.ilisi.mean(), g.ari.mean()
        wd = (g.ilisi.max() - g.ilisi.min()) + 1.3
        ht = (g.ari.max() - g.ari.min()) + 0.11
        ax.add_patch(
            Ellipse(
                (cx, cy),
                wd,
                ht,
                facecolor="#f2f2f2",
                edgecolor="#9a9a9a",
                lw=0.7,
                ls="--",
                zorder=0,
            )
        )
        ax.text(
            cx,
            cy + ht / 2 + 0.015,
            dataset_label(ds),
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#444444",
        )
    for ml in ["SABER", "scProtein", "omicsGMF"]:
        g = m[m.ml == ml]
        ax.scatter(
            g.ilisi,
            g.ari,
            s=26,
            color=color_for(ml),
            edgecolor="white",
            linewidth=0.5,
            label=disp.get(ml, ml),
            zorder=3,
        )
    ax.set_xlabel("Batch mixing (iLISI)")
    ax.set_ylabel("Cell-type agreement (ARI)")
    ax.set_ylim(0, 1.12)
    ax.set_xlim(0, 12.5)
    top_legend(ax, ncol=3)
    shapes = {"SABER": ("o", 48, False), "scPROTEIN": ("^", 22, False), "omicsGMF": ("o", 8, True)}
    for collection in ax.collections:
        shape, size, filled = shapes[collection.get_label()]
        marker = MarkerStyle(shape)
        collection.set_paths([marker.get_path().transformed(marker.get_transform())])
        hue = collection.get_facecolors()[0]
        collection.set_sizes([size])
        collection.set_edgecolor(hue)
        collection.set_linewidth(0.8)
        collection.set_facecolor(hue if filled else "none")
    top_legend(ax, ncol=3)
    save(fig, 6)


def random_holdout():
    table = read_panel(7)
    methods = ["Cell mean", "SABER no PLM", "PLM-ridge", "PLM-kNN", "SABER", "Fused", "Permuted"]
    fig, ax = plt.subplots(figsize=(6.95, 2.55))
    fig.subplots_adjust(left=0.092, right=0.992, top=0.76, bottom=0.16)
    width = 0.8 / len(methods)
    for i, name in enumerate(methods):
        s = table[table.method == name].set_index("dataset").loc[datasets]
        ax.bar(
            np.arange(4) + (i - 3) * width,
            s["mean"],
            yerr=s["std"],
            width=width * 0.92,
            color=color(name),
            hatch="////" if name == "Permuted" else None,
            edgecolor="#516f80" if name == "Permuted" else "white",
            linewidth=0.35,
            label=aliases.get(name, name),
            error_kw=ERR,
        )
    ax.axhline(0, color="#555555", lw=0.55)
    ax.set_xticks(range(4), [dataset_label(d) for d in datasets])
    ax.set_ylabel("Per-protein Pearson r")
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 4, 1, 5, 2, 6, 3]
    top_legend(ax, [handles[i] for i in order], [labels[i] for i in order], ncol=4)
    save(fig, 7)


def species_control():
    data = read_panel(8)
    fig, ax = plt.subplots(figsize=(3.4, 2.17))
    fig.subplots_adjust(left=0.17, right=0.99, bottom=0.15, top=0.84)
    for j, method in enumerate(["SABER", "SABER no PLM", "Species only"]):
        d = data[data.method_label == method].set_index("species").loc[["Yeast", "E. coli"]]
        ax.bar(
            np.arange(2) + (j - 1) * 0.26,
            d["mean"],
            yerr=d.sd,
            width=0.244,
            color=color(method),
            label=aliases.get(method, method),
            error_kw=ERR,
        )
    ax.set_xticks(range(2), ["Yeast", "E. coli"])
    ax.set_ylabel("Fold-change MAE (log₂)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=7.5)
    save(fig, 8)


def cell_cycle():
    data = read_panel(9)
    means = data.pivot(index="gene", columns="method", values="delta")
    genes = means.SABER.sort_values(ascending=False).index
    methods = ["Observed", "Cell mean", "KNN", "omicsGMF", "PIMMS-DAE", "SABER"]
    fraction = data.groupby("gene").detection_fraction.first()
    fig, axes = plt.subplots(2, 4, figsize=(173 * mm, 72 * mm), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.996, bottom=0.05, top=0.78, hspace=0.45, wspace=0.18)
    for ax, gene in zip(axes.flat, genes):
        ax.grid(False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.bar(range(6), means.loc[gene, methods], width=0.72, color=[color(m) for m in methods])
        ax.axhline(0, lw=0.6, color="#555555")
        ax.set_xticks([])
        ax.set_title(f"{gene} ({fraction[gene]:.0%} detected)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    fig.supylabel("Mitotic protein − ribosomal |r|", fontsize=8.5, x=0.007)
    fig.legend(
        handles=[Patch(color=color(m), label=m) for m in methods],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=6,
        borderpad=0.1,
        fontsize=7.2,
    )
    save(fig, 9)


def spearman_by_fraction():
    summ = read_panel(10)
    methods = ["SABER", "SABER no PLM", "PIMMS-DAE", "omicsGMF"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    fr = sorted(summ.missing_fraction.astype(float).unique())
    for m in methods:
        r = (
            summ[summ.method_label == m]
            .assign(f=lambda t: t.missing_fraction.astype(float))
            .set_index("f")
            .reindex(fr)
        )
        ax.plot(
            np.array(fr) * 100,
            r["mean"],
            marker="o",
            ms=2.8,
            lw=1.2,
            color=color_for(m),
            label=m,
            ls="--" if m == "SABER no PLM" else "-",
        )
    ax.set_xticks([10, 30, 50, 70, 90])
    ax.set_xlabel("Injected missingness (%)")
    ax.set_ylabel(r"Per-protein Spearman $\rho$")
    top_legend(ax, ncol=2)
    save(fig, 10)


def alternative_metrics():
    from scipy.stats import wilcoxon

    df = pd.read_csv(manuscript_source() / "Fig3" / "imputation_80_per_seed.csv")
    df["method_label"] = [method_label(m, c) for m, c in zip(df.method, df.condition)]
    methods = ["SABER", "SABER no PLM", "PIMMS-DAE", "omicsGMF", "KNN", "Cell mean"]
    comp = [m for m in methods if m not in ("SABER", "SABER no PLM")]
    fig, axes = plt.subplots(2, 1, figsize=(FULL_W, 4.0))
    for k, (ax, (met, ylab, higher)) in enumerate(
        zip(
            axes,
            [("spearman_missing_mean", r"Spearman $\rho$", True), ("mae_missing", "MAE", False)],
        )
    ):
        sub = df[df.metric == met]
        sub = sub.groupby(["dataset", "method_label", "seed"], as_index=False)["value"].mean()
        summ = read_panel(11).query("metric == @met")
        summ = summ[summ.method_label.isin(methods)]
        offs = grouped_bar(ax, summ, methods)
        ymax = float((summ["mean"] + summ["sd"]).max())
        for xi, d in enumerate(datasets):
            o = summ[(summ.dataset == d) & summ.method_label.isin(comp)]
            best = o.loc[o["mean"].idxmax() if higher else o["mean"].idxmin(), "method_label"]
            piv = sub[sub.dataset == d].pivot_table(
                index="seed", columns="method_label", values="value"
            )
            pair = piv[["SABER", best]].dropna()
            if len(pair) >= 6:
                p = wilcoxon(
                    pair["SABER"], pair[best], alternative="greater" if higher else "less"
                ).pvalue
                if p < 0.05:
                    r = summ[(summ.dataset == d) & (summ.method_label == "SABER")].iloc[0]
                    ax.text(
                        xi + offs[0],
                        r["mean"] + r["sd"] + 0.01 * ymax,
                        "*",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )
        ax.axhline(0, color="#bbbbbb", lw=0.5)
        ax.set_ylabel(ylab)
        letter(ax, "ab"[k], x=-0.085)
        if k == 0:
            top_legend(ax, ncol=6, y=1.06)
    fig.tight_layout(h_pad=1.0)
    save(fig, 11)


def observed_entries():
    summ = read_panel(12)
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    w = 0.36
    for i, (pos, lab, hatch) in enumerate(
        [
            ("observed", "Observed entries (model input)", None),
            ("missing", "Injected-missing entries", "////"),
        ]
    ):
        r = summ[summ.position == pos].set_index("dataset").reindex(datasets)
        ax.bar(
            np.arange(len(datasets)) + (i - 0.5) * w,
            r["mean"],
            width=w * 0.92,
            yerr=r["sd"],
            color=color_for("SABER"),
            edgecolor="white",
            linewidth=0.3,
            hatch=hatch,
            label=lab,
            error_kw=ERR,
        )
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([dataset_label(d) for d in datasets])
    ax.set_ylabel("Per-protein Pearson r")
    ax.set_ylim(0, 1)
    top_legend(ax, ncol=2)
    save(fig, 12)


if __name__ == "__main__":
    fig_S1()
    with mpl.rc_context():
        get_plt()
        missing_grid()
    expansion_lines(3)
    liver_overview()
    expansion_lines(5)
    cell_embedding()
    random_holdout()
    species_control()
    cell_cycle()
    spearman_by_fraction()
    alternative_metrics()
    observed_entries()
