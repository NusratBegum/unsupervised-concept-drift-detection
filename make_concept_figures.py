# SPDX-FileCopyrightText: 2026 Nusrat Begum <nusrat.beg@student.mahidol.ac.th>
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# See LICENSE-EADD for full terms. Noncommercial use only.
"""Vector concept figures for thesis Chapter 2 (experiments/results_final/figures/).
  fig_c2st_concept.pdf: no drift vs drift as a classifier sees it
  fig_drift_patterns.pdf: the four drift patterns of the synthetic streams used in the thesis
  fig_drift_nature.pdf: feature drift, concept drift and label shift on a spam-filter example
  fig_localisation.pdf: drift localisation by samples and by features
Style: docs/design/MU-IEEE-Paper.md in the workspace (5.8 in wide, Arial 8-9 pt, 1 pt axes,
reference = blue dashed + hatch, current = green solid, highlights = amber dashed).
  python make_concept_figures.py"""
import os

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import ScaledTranslation
from scipy.stats import norm

from synthetic_streams import POINTS, SyntheticStream

OUT = os.path.join("experiments", "results_final", "figures")
BLUE, GREEN, AMBER, NEUTRAL, INK = "#0035AD", "#006C6C", "#D55E00", "#595959", "#1A1A1A"
GREEN_TINT, AMBER_TINT = "#E6F0F0", "#FBEADF"
PURPLE = "#6A3D9A"
PATTERN_COLOR = {"Abrupt": BLUE, "Gradual": GREEN, "Incremental": AMBER, "Recurring": PURPLE}
BAND = "#DDDDDD"  # transition bands remain distinct from the white background in grayscale
DOT_ALPHA = 0.45  # Neutral at 45% prints as light grey, below the moving-mean line in grayscale
DASH = (0, (4, 2))
BAND_HATCH = "//"  # transition bands: sparse amber hatch over the amber tint; "////" outweighed the mean line in gs/Quartz renders
BAND_HATCH_LW = 0.35  # thinner than the 0.5 pt rc default so the band stays below the 1.2 pt mean line
WIDTH = 5.8  # thesis text width in inches; included at \textwidth, so 1:1
plt.rcParams.update({
    # Arial Unicode MS only supplies glyphs Arial lacks (the "≫" in panel (b))
    "font.family": ["Arial", "Arial Unicode MS"], "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 1.0,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.cal": "Arial", "mathtext.fallback": None,
    "pdf.fonttype": 42, "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03})


def panel_label(ax, letter, text, loc, xy, dy_pt=0):
    """Bold "(a)" plus plain text on one baseline. Plain text, not mathtext, so glyphs Arial lacks
    fall back to Arial Unicode MS (mathtext would draw a placeholder)."""
    row = HPacker(children=[TextArea(f"({letter})", textprops=dict(size=9, weight="bold", family="Arial")),
                            TextArea(text, textprops=dict(size=9))], align="baseline", pad=0, sep=2.5)
    trans = ax.transAxes + ScaledTranslation(0, dy_pt / 72, ax.figure.dpi_scale_trans)
    ax.add_artist(AnchoredOffsetbox(loc, child=row, pad=0, borderpad=0, frameon=False,
                                    bbox_to_anchor=xy, bbox_transform=trans))


def concept():
    x = np.linspace(-4, 9, 600)
    r = norm.pdf(x, 2.0, 1.0)
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.0), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.075)  # 0.30 in between the panel boxes
    # words, not "≈"/"≫": the advisor marked the symbol shorthand in prose (rulebook R11)
    # (a) equal distributions; (b) the same distribution moved: only the mean changes
    for ax, mu, letter, name in ((axs[0], 2.0, "a", "No Drift, AUC near 0.5"),
                                 (axs[1], 5.5, "b", "Mean Shift, AUC Well above 0.5")):
        c = norm.pdf(x, mu, 1.0)
        # curves and fills stop where the density is below 1e-3, so no flat tail runs along the axis
        ax.fill_between(x, c, where=c > 1e-3, fc=GREEN_TINT, lw=0)
        ax.fill_between(x, r, where=r > 1e-3, fc="none", ec=BLUE, hatch="///", lw=0)
        ax.plot(np.where(c > 1e-3, x, np.nan), c, color=GREEN, lw=1.2, solid_capstyle="butt")
        ax.plot(np.where(r > 1e-3, x, np.nan), r, color=BLUE, lw=1.2, ls=DASH)
        panel_label(ax, letter, "", "lower left", (0, 1), dy_pt=4)
        ax.set_xlim(-4, 9); ax.set_ylim(0, 0.46)
        ax.set_xticks([-4, 0, 4, 8]); ax.set_yticks([0, 0.2, 0.4])
        ax.set_xlabel("Feature Value $x$")
    # the shift of the mean, drawn above both peaks so it crosses no fill
    axs[1].annotate("", xy=(5.5, 0.43), xytext=(2.0, 0.43),
                    arrowprops=dict(arrowstyle="-|>", color=NEUTRAL, lw=1.0, mutation_scale=8, shrinkA=0, shrinkB=0))
    axs[0].set_ylabel("Density")
    # every legend: outside the plots, top right, one entry per row (student, 29 Nov)
    fig.legend(handles=[Patch(fc="white", ec=BLUE, hatch="///", ls="--", lw=1.0, label="Reference"),
                        Patch(fc=GREEN_TINT, ec=GREEN, lw=1.0, label="Current")],
               loc="outside right upper", ncol=1, handlelength=1.6, handleheight=0.9)
    fig.savefig(os.path.join(OUT, "fig_c2st_concept.pdf"))


def patterns():
    kinds = ("Abrupt", "Gradual", "Incremental", "Recurring")
    fig, axs = plt.subplots(4, 1, figsize=(WIDTH, 4.0), sharex=True, sharey=True, layout="constrained")
    for ax, letter, kind in zip(axs, "abcd", kinds):
        pattern_panel(ax, kind)
        panel_label(ax, letter, kind, "upper left", (0.008, 0.94))
        ax.tick_params(axis="x", bottom=ax is axs[-1])
    axs[0].set_xlim(0, 20_000); axs[0].set_ylim(-4.5, 6.8)  # every plotted point lies in [-4.1, 6.0]
    axs[-1].set_xticks(range(0, 20_001, 5_000))
    axs[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axs[-1].set_xlabel("Sample")
    fig.supylabel("Drifting Feature", fontsize=9)
    fig.legend(
        handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=NEUTRAL, mec="none", alpha=0.8,
                        label="Every 10th Sample"),
                 *[Line2D([], [], color=c, lw=1.4, label=f"Moving Mean, {k}") for k, c in PATTERN_COLOR.items()],
                 Line2D([], [], color=INK, lw=0.8, ls=DASH, label="Drift Point"),
                 Patch(fc=BAND, lw=0, label="Transition")],
        loc="outside right upper", ncol=1, handlelength=1.8, handletextpad=0.5)
    fig.savefig(os.path.join(OUT, "fig_drift_patterns.pdf"))



NATURE = ("Before", "Feature Drift", "Concept Drift", "Label Shift")


def nature_data():
    rng = np.random.default_rng(7)
    normal = rng.normal([2.0, 2.0], 0.55, (40, 2))
    spam = rng.normal([5.0, 5.0], 0.55, (40, 2))
    extra = rng.normal([5.0, 5.0], 0.55, (40, 2))
    return normal, spam, extra


def nature_panel(ax, kind, data):
    """One drift type on a spam filter with two features. Concept drift keeps every email of "Before" in place
    and only relabels the ones between the old and the new boundary, so P(X) is unchanged there."""
    normal, spam, extra = data
    old = lambda x: 7.0 - x  # boundary before: spam above it
    new = lambda x: 4.4 - x  # spammers now write with fewer links and capitals
    xs = np.linspace(0, 7.5, 2)
    n, sp = {"Before": (normal, spam), "Feature Drift": (normal + [1.2, -0.9], spam + [1.2, -0.9]),
             "Label Shift": (normal[:10], np.vstack([spam, extra])), "Concept Drift": (None, None)}[kind]
    if kind == "Concept Drift":
        pts = np.vstack([normal, spam])
        is_spam = pts[:, 1] > new(pts[:, 0])
        n, sp = pts[~is_spam], pts[is_spam]
        ax.plot(xs, new(xs), color=AMBER, lw=1.4, zorder=1)
    ax.plot(xs, old(xs), color=INK, lw=1.0, ls=DASH, zorder=1)
    ax.scatter(n[:, 0], n[:, 1], s=16, marker="o", fc=BLUE, ec="white", lw=0.5, zorder=2)
    ax.scatter(sp[:, 0], sp[:, 1], s=16, marker="s", fc=GREEN, ec="white", lw=0.5, zorder=2)
    ax.set_xlim(0, 7.5); ax.set_ylim(0, 7.5); ax.set_xticks([0, 2, 4, 6]); ax.set_yticks([0, 2, 4, 6])


def nature_legend(fig, after=True):
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc=BLUE, mec="white", label="Normal Email"),
         Line2D([], [], ls="", marker="s", ms=5, mfc=GREEN, mec="white", label="Spam"),
         Line2D([], [], color=INK, lw=1.0, ls=DASH, label="Boundary Before"),
         Line2D([], [], color=AMBER, lw=1.4, label="Boundary After")]
    fig.legend(handles=h if after else h[:3], loc="outside right upper", ncol=1, handlelength=1.8)


def drift_nature():
    data = nature_data()
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 4.2), sharex=True, sharey=True, layout="constrained")
    for ax, letter, kind in zip(axs.flat, "abcd", NATURE):
        nature_panel(ax, kind, data)
        panel_label(ax, letter, kind, "lower left", (0, 1), dy_pt=3)
    for ax in axs[1]: ax.set_xlabel("Links per Email")
    for ax in axs[:, 0]: ax.set_ylabel("Capital Words")
    nature_legend(fig)
    fig.savefig(os.path.join(OUT, "fig_drift_nature.pdf"))


def pattern_panel(ax, kind):
    s = SyntheticStream(kind, 0)
    v = s.X[:, 0]
    t = np.arange(len(v))
    for p in POINTS:
        if kind in ("Gradual", "Incremental"):
            ax.axvspan(p, p + 1000, fc=BAND, lw=0, zorder=0)
        ax.axvline(p, color=INK, ls=DASH, lw=0.8, zorder=2)
    ax.scatter(t[::10], v[::10], s=1.5, color=NEUTRAL, alpha=DOT_ALPHA, lw=0, zorder=1)
    m = np.convolve(v, np.ones(200) / 200, mode="same")
    ax.plot(t[100:-100], m[100:-100], color=PATTERN_COLOR[kind], lw=1.4, zorder=3)
    ax.set_xlim(0, 20_000); ax.set_ylim(-4.5, 6.8); ax.set_yticks([-3, 0, 3, 6])
    ax.set_xticks(range(0, 20_001, 5_000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def type_slides():
    """One image per drift type (PDF for print, PNG at 300 dpi for slides): docs/defense/deck/img/types."""
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "defense", "deck", "img", "types")
    os.makedirs(out, exist_ok=True)
    data = nature_data()
    for kind in NATURE:
        fig, ax = plt.subplots(figsize=(4.2, 2.8), layout="constrained")
        nature_panel(ax, kind, data)
        ax.set_title(kind, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Links per Email"); ax.set_ylabel("Capital Words")
        nature_legend(fig, after=kind == "Concept Drift")
        name = "type_" + kind.lower().replace(" ", "_")
        fig.savefig(os.path.join(out, name + ".pdf")); fig.savefig(os.path.join(out, name + ".png"), dpi=300)
        plt.close(fig)
    for kind in PATTERN_COLOR:
        fig, ax = plt.subplots(figsize=(5.2, 2.2), layout="constrained")
        pattern_panel(ax, kind)
        ax.set_title(f"{kind} Drift", loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Sample"); ax.set_ylabel("Drifting Feature")
        handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=NEUTRAL, mec="none", alpha=0.8, label="Every 10th Sample"),
                   Line2D([], [], color=PATTERN_COLOR[kind], lw=1.4, label="Moving Mean"),
                   Line2D([], [], color=INK, lw=0.8, ls=DASH, label="Drift Point")]
        if kind in ("Gradual", "Incremental"):
            handles.append(Patch(fc=BAND, lw=0, label="Transition"))
        fig.legend(handles=handles, loc="outside right upper", ncol=1, handlelength=1.8)
        name = "type_" + kind.lower()
        fig.savefig(os.path.join(out, name + ".pdf")); fig.savefig(os.path.join(out, name + ".png"), dpi=300)
        plt.close(fig)


def localisation():
    """(a) which samples changed: a region of the data space; (b) which features changed: a size per feature."""
    old = [(0.4, 0.5), (0.9, 1.2), (1.3, 0.4), (1.7, 2.1), (2.2, 0.9), (2.5, 1.6), (2.8, 2.6), (0.6, 2.4), (1.2, 2.9),
           (2.1, 0.3), (3.0, 0.7), (3.6, 1.1), (4.3, 0.5), (4.6, 1.3), (0.3, 1.7), (1.9, 1.4), (2.6, 0.5), (3.9, 0.4)]
    new = [(3.5, 2.0), (3.9, 2.5), (4.4, 2.1), (3.6, 2.7), (4.5, 2.8), (4.1, 1.9), (3.4, 2.4)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.2), layout="constrained")
    a.add_patch(plt.Rectangle((3.2, 1.7), 1.6, 1.3, fc=AMBER_TINT, ec=AMBER, ls=DASH, lw=1.0, zorder=0))
    a.scatter(*zip(*old), s=18, fc=NEUTRAL, ec="white", lw=0.5, zorder=2)
    a.scatter(*zip(*new), s=18, fc=AMBER, ec="white", lw=0.5, zorder=2)
    a.set_xlim(0, 5); a.set_ylim(0, 3.2); a.set_xticks([]); a.set_yticks([])
    a.set_xlabel("Feature $x_1$"); a.set_ylabel("Feature $x_2$")
    panel_label(a, "a", "Sample Localisation", "lower left", (0, 1), dy_pt=3)
    h = [0.3, 2.6, 0.2, 0.4, 2.1, 0.25]
    b.bar(range(1, 7), h, width=0.6, color=[AMBER if v > 1 else NEUTRAL for v in h], ec="white", lw=0.5)
    b.set_xticks(range(1, 7), [f"$x_{i}$" for i in range(1, 7)]); b.set_yticks([])
    b.set_xlabel("Feature"); b.set_ylabel("Size of Change")
    panel_label(b, "b", "Feature Localisation", "lower left", (0, 1), dy_pt=3)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=NEUTRAL, mec="white", label="Unchanged"),
                        Line2D([], [], ls="", marker="o", ms=5, mfc=AMBER, mec="white", label="Changed")],
               loc="outside right upper", ncol=1)
    fig.savefig(os.path.join(OUT, "fig_localisation.pdf"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    concept()
    patterns()
    drift_nature()
    localisation()
    type_slides()
