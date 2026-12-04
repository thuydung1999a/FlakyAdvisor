"""Regenerate the bar and scatter figures of the FlakyAdvisor paper as vector PDFs.

  fig2_standalone.pdf -> paper Fig. 2 (standalone LLM accuracy; values of Table II)
  fig4_subsets.pdf    -> paper Fig. 3 (LOFO accuracy and AUROC of the 31 LLM subsets;
                         values of results/extended_analysis/csv/llm_subsets.csv)
  fig3_consensus.pdf  -> paper Fig. 4 (accuracy by consensus level; values of Table VIII)
The plotted values are copied into this file from those tables.
Usage: python scripts/analysis/make_figures.py [OUT_DIR]   (default: results/figures)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral",      # Times-like, matches IEEEtran body text
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "hatch.linewidth": 0.6,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

LIGHT = "#c6dbef"   # light fill + hatch: readable in grayscale
DARK = "#2b5c8a"    # dark solid fill
EDGE = "#1a1a1a"
WIDTH_IN = 3.45     # IEEE column width ~3.5 in

# (subset, LOFO accuracy %, disagreement AUROC); C/D/G/L/O = Claude/DeepSeek/Gemini/Llama/OpenAI
SUBSETS = {
    "fs": [('C', 70.95, 0.7095), ('D', 70.71, 0.6876), ('G', 76.67, 0.7524), ('L', 51.79, 0.5457),
           ('O', 74.17, 0.7079), ('C+D', 69.52, 0.7306), ('C+G', 73.93, 0.7833), ('C+L', 64.4, 0.6939),
           ('C+O', 71.43, 0.7466), ('D+G', 72.02, 0.763), ('D+L', 64.76, 0.6707), ('D+O', 71.9, 0.7284),
           ('G+L', 66.9, 0.7252), ('G+O', 74.05, 0.7669), ('L+O', 64.17, 0.6907), ('C+D+G', 72.26, 0.7773),
           ('C+D+L', 71.07, 0.7346), ('C+D+O', 72.02, 0.7531), ('C+G+L', 74.64, 0.78), ('C+G+O', 74.4, 0.7837),
           ('C+L+O', 71.43, 0.7496), ('D+G+L', 72.86, 0.7596), ('D+G+O', 74.05, 0.7666), ('D+L+O', 71.31, 0.7316),
           ('G+L+O', 75.36, 0.7688), ('C+D+G+L', 70.95, 0.7799), ('C+D+G+O', 73.1, 0.779),
           ('C+D+L+O', 72.14, 0.7566), ('C+G+L+O', 72.62, 0.7886), ('D+G+L+O', 74.52, 0.7727),
           ('C+D+G+L+O', 73.93, 0.7854)],
    "zs": [('C', 68.93, 0.6533), ('D', 69.4, 0.6368), ('G', 76.07, 0.7327), ('L', 50.0, 0.6067),
           ('O', 69.76, 0.6521), ('C+D', 69.52, 0.6677), ('C+G', 70.48, 0.7377), ('C+L', 65.83, 0.6795),
           ('C+O', 68.69, 0.6805), ('D+G', 71.31, 0.7254), ('D+L', 65.36, 0.6681), ('D+O', 69.4, 0.6649),
           ('G+L', 68.93, 0.7361), ('G+O', 71.67, 0.7272), ('L+O', 64.76, 0.6762), ('C+D+G', 70.24, 0.7316),
           ('C+D+L', 70.36, 0.6914), ('C+D+O', 70.6, 0.6853), ('C+G+L', 73.81, 0.748), ('C+G+O', 69.64, 0.7353),
           ('C+L+O', 69.4, 0.6999), ('D+G+L', 74.4, 0.7374), ('D+G+O', 70.83, 0.7224), ('D+L+O', 70.12, 0.6886),
           ('G+L+O', 73.81, 0.74), ('C+D+G+L', 71.9, 0.7375), ('C+D+G+O', 71.19, 0.7316),
           ('C+D+L+O', 70.24, 0.6993), ('C+G+L+O', 72.38, 0.7429), ('D+G+L+O', 73.1, 0.732),
           ('C+D+G+L+O', 72.26, 0.7354)],
}


def _style(ax, ylabel, ymax):
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linewidth=0.4, color="#d0d0d0")
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)


def _label(ax, x, mean, sd):
    ax.text(x, mean + sd + 1.0, f"{mean:.1f}", ha="center", va="bottom", fontsize=7,
            zorder=4, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))


def fig2():
    # Table III: standalone top-1 accuracy, mean and SD over three runs
    llms = ["Claude", "DeepSeek", "Gemini", "OpenAI", "Llama"]
    zs_m = [50.8, 52.9, 59.8, 50.2, 47.5]
    zs_s = [0.9, 1.9, 1.5, 0.9, 0.0]
    fs_m = [61.4, 57.5, 65.1, 61.4, 35.7]
    fs_s = [1.6, 1.2, 1.1, 0.9, 0.0]

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 1.85))
    w = 0.38
    xs = range(len(llms))
    err = dict(ecolor=EDGE, elinewidth=0.7, capsize=2, capthick=0.7)
    ax.bar([x - w / 2 for x in xs], zs_m, w, yerr=zs_s, color=LIGHT, edgecolor=EDGE,
           linewidth=0.6, hatch="////", label="Zero-shot", error_kw=err)
    ax.bar([x + w / 2 for x in xs], fs_m, w, yerr=fs_s, color=DARK, edgecolor=EDGE,
           linewidth=0.6, label="Few-shot", error_kw=err)
    for x, m, s in zip(xs, zs_m, zs_s):
        _label(ax, x - w / 2, m, s)
    for x, m, s in zip(xs, fs_m, fs_s):
        _label(ax, x + w / 2, m, s)
    ax.axhline(62.5, color=EDGE, linestyle=(0, (5, 2.5)), linewidth=1.1, zorder=3,
               label="FlakyLens (62.5%)")
    ax.set_xticks(list(xs), llms)
    _style(ax, "Top-1 accuracy (%)", 86)
    ax.legend(loc="upper center", frameon=False, ncol=3, handlelength=1.8,
              columnspacing=1.0, bbox_to_anchor=(0.5, 1.04))
    fig.savefig(OUT / "fig2_standalone.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig3():
    # Table IX: few-shot, mean and SD over three runs; post-R1 uses R1(k = 2)
    groups = ["HIGH\n$A(x)\\geq 4$\n$n$ = 118–121",
              "MEDIUM\n$2\\leq A(x)\\leq 3$\n$n$ = 64–68",
              "LOW\n$A(x)\\leq 1$\n$n$ = 94–98"]
    base_m, base_s = [83.8, 70.9, 30.3], [0.2, 0.8, 0.5]
    r1_m, r1_s = [83.8, 74.5, 64.5], [0.2, 3.9, 0.7]

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 1.9))
    w = 0.36
    xs = range(len(groups))
    err = dict(ecolor=EDGE, elinewidth=0.7, capsize=2, capthick=0.7)
    ax.bar([x - w / 2 for x in xs], base_m, w, yerr=base_s, color=LIGHT, edgecolor=EDGE,
           linewidth=0.6, hatch="////", label="FlakyLens", error_kw=err)
    ax.bar([x + w / 2 for x in xs], r1_m, w, yerr=r1_s, color=DARK, edgecolor=EDGE,
           linewidth=0.6, label="After R1($k$ = 2)", error_kw=err)
    for x, m, s in zip(xs, base_m, base_s):
        _label(ax, x - w / 2, m, s)
    for x, m, s in zip(xs, r1_m, r1_s):
        _label(ax, x + w / 2, m, s)
    ax.set_xticks(list(xs), groups)
    _style(ax, "Top-1 accuracy (%)", 100)
    ax.legend(loc="upper center", frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.1))
    fig.savefig(OUT / "fig3_consensus.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig4():
    # All 31 LLM subsets: LOFO accuracy (left) and disagreement AUROC (right) versus number of LLMs
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 1.95))
    style = {"fs": dict(dx=-0.13, face=DARK, label="Few-shot"),
             "zs": dict(dx=0.13, face="white", label="Zero-shot")}
    for ax, col, ylab in ((axes[0], 1, "LOFO accuracy (%)"), (axes[1], 2, "Disagreement AUROC")):
        for mode, st in style.items():
            for name, *vals in SUBSETS[mode]:
                n = name.count("+") + 1
                y = vals[col - 1]
                if name == "G":
                    ax.scatter(n + st["dx"], y, marker="*", s=60, facecolor=st["face"], edgecolor=EDGE,
                               linewidth=0.7, zorder=4)
                elif n == 5:
                    ax.scatter(n + st["dx"], y, marker="s", s=22, facecolor=st["face"], edgecolor=EDGE,
                               linewidth=0.7, zorder=4)
                else:
                    ax.scatter(n + st["dx"], y, marker="o", s=10, facecolor=st["face"], edgecolor=EDGE,
                               linewidth=0.5, zorder=3, alpha=0.85)
        ax.set_xticks(range(1, 6))
        ax.set_xlim(0.5, 5.5)
        ax.set_xlabel("Number of LLMs")
        ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, linewidth=0.4, color="#d0d0d0")
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.6)
    axes[0].axhline(62.5, color=EDGE, linestyle=(0, (5, 2.5)), linewidth=0.9, zorder=2)
    axes[0].text(5.45, 61.2, "FlakyLens", ha="right", va="top", fontsize=7)
    axes[0].set_ylim(48, 80)
    axes[1].set_ylim(0.53, 0.81)
    handles = [Line2D([], [], marker="o", ls="", mfc=DARK, mec=EDGE, ms=4, label="Few-shot"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=EDGE, ms=4, label="Zero-shot"),
               Line2D([], [], marker="*", ls="", mfc="white", mec=EDGE, ms=8, label="Gemini alone"),
               Line2D([], [], marker="s", ls="", mfc="white", mec=EDGE, ms=4.5, label="Five LLMs")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.06), handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig4_subsets.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
