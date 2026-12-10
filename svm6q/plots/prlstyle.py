"""Shared figure style: LaTeX text in the journal font, single-column width 3.375 in, colour-blind-safe palette."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#AA3377",
       "grey": "#666666", "sky": "#56B4E9", "black": "#222222"}
W1 = 3.375          # single column (in)
W2 = 7.0            # double column (in)


def panel(ax, label, loc="tr"):
    """Panel letter at a fixed 5 pt inset from the chosen corner (tr, tl, br, bl), the same in every figure."""
    right, top = "r" in loc, "t" in loc
    ax.annotate(label, (float(right), float(top)), xycoords="axes fraction", xytext=(-5 if right else 5, -5 if top else 5),
                textcoords="offset points", ha="right" if right else "left", va="top" if top else "bottom", fontsize=8.5)


def setup():
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}",
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 300,
    })
    return plt
