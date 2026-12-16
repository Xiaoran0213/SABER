"""Render the single-study liver expansion panels of Fig. 2 from per-seed tables."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from style import color_for, get_plt
from saber.paths import figures_root

SOURCE_DATA = REPO / "results/source_data/case_study/liver_external"
DEFAULT_OUT = figures_root() / "fig2"
REFERENCES = ["EasySCP", "Ben-Moshe", "Kang"]
METHODS = [("SABER", "SABER", "SABER"), ("SABER-noPLM", "no-PLM", "SABER no PLM"),
           ("PLM-kNN", "PLM-kNN", "PLM-kNN"), ("PLM-ridge", "PLM-ridge", "PLM-ridge")]


def panel_axes(plt):
    # Fig. 2b–e use 88 × 59 mm panels at manuscript placement size.
    width, height = 88, 59
    left, bottom, top, right = 16, 13, 11, 3
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    ax = fig.add_axes([left / width, bottom / height,
                       (width - left - right) / width, (height - bottom - top) / height])
    ax.tick_params(length=2.5, width=.6, pad=2)
    ax.grid(axis="y", color="#e6e6e6", lw=.45)
    ax.axhline(0, color="#555555", lw=.65)
    return fig, ax


def save_panel(plt, fig, ax, out, name, columns):
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), ncol=columns, frameon=False,
              handlelength=.85, handletextpad=.3, columnspacing=.68, borderaxespad=0)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / "SVG" / f"{name}.svg")
    plt.close(fig)


def render(source_data, out):
    profiles = pd.read_csv(source_data / "profiles.csv")
    table = pd.read_csv(source_data / "agreement.csv")
    common = table.loc[table.panel.eq("common")]
    if common.n_proteins.nunique() != 1:
        raise ValueError("All references and methods must use the same common target panel")
    out = Path(out)
    (out / "SVG").mkdir(parents=True, exist_ok=True)
    plt = get_plt()
    with plt.rc_context({"font.size": 7.5, "axes.labelsize": 8.5, "axes.linewidth": .6,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.grid": False, "svg.fonttype": "none", "savefig.bbox": None}):
        fig, ax = panel_axes(plt)
        bins = np.arange(1, 9)
        for zone, label, color, offset in [("CV", "Pericentral", "#CC79A7", -.18),
                                           ("PV", "Periportal", "#009E73", .18)]:
            group = profiles.loc[profiles.zone.eq(zone)]
            counts = group.n_proteins.unique()
            per_seed = group.pivot(index="seed", columns="bin", values="mean").loc[:, bins]
            if len(counts) != 1 or per_seed.isna().any().any():
                raise ValueError(f"Incomplete profiles for {zone}")
            ax.bar(bins + offset, per_seed.mean(), width=.33, color=color,
                   label=f"{label} ({counts[0]})")
        ax.set(xticks=bins, xlim=(.45, 8.55), xlabel="Rosenberger position, central → portal")
        ax.set_ylabel("Centered abundance", labelpad=1)
        limit = 1.16 * max(abs(v) for v in ax.dataLim.intervaly)
        ax.set_ylim(-limit, limit)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], symmetric=True))
        save_panel(plt, fig, ax, out, "Fig2f_external_zonation", 2)

        fig, ax = panel_axes(plt)
        x = np.arange(len(REFERENCES))
        for j, (method, label, palette_key) in enumerate(METHODS):
            rows = common.loc[common.method.eq(method)]
            estimates = rows.pivot(index="seed", columns="reference", values="rho").loc[:, REFERENCES]
            if estimates.isna().any().any():
                raise ValueError(f"Incomplete gradient estimates for {method}")
            sds = estimates.std() if len(estimates) > 1 else None
            ax.bar(x + (j - 1.5) * .195, estimates.mean(), width=.174, label=label,
                   color=color_for(palette_key), yerr=sds,
                   error_kw=dict(lw=.75, capsize=1.6, capthick=.7))
        ax.set(xticks=x, xticklabels=REFERENCES, xlabel="External liver study",
               ylabel="Gradient agreement")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        save_panel(plt, fig, ax, out, "Fig2g_gradient_agreement", 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, default=SOURCE_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    render(args.source_data, args.out)


if __name__ == "__main__":
    main()
