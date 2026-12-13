"""Paper End Matter figure: binding of every state relative to its lowest threshold, variational (filled) and GFMC
evolved from it (open, with errors).  (a) dibaryons of one and two flavours, (b) tetraquarks and pentaquarks.
usage: python plots/fig6_states.py all_states.json out.pdf"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W2, panel, setup  # noqa: E402

plt = setup()
D = json.load(open(sys.argv[1]))
out = sys.argv[2]
SECT = {"one flavor": "#1b4f8a", "two flavors, LO": COL["green"], "tetraquarks": COL["orange"], "pentaquarks": COL["purple"]}
DY = 0.17                                            # vertical offset of the two points of one state (row units)


def draw(ax, rows, xlim):
    y, ticks, labels, colours, c = 0.0, [], [], [], None
    for r in rows:
        if "sect" in r:                              # section header row
            if ticks:
                y -= 0.4
            c = SECT[r["sect"]]
            ticks.append(y); labels.append(r"\textit{" + r["sect"] + "}"); colours.append(COL["grey"])
            y -= 1
        ticks.append(y); labels.append(r["label"]); colours.append(c)
        v, g, e = r["var"], r["gfmc"], r["err"]
        if v > xlim[1]:                              # off scale: value at the edge
            ax.annotate(rf"${v:.1f}\%$ and ${g:.1f}({10 * e:.0f})\%$", (xlim[1], y), xytext=(-4, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=7, color=c)
            ax.plot(xlim[1], y, ">", color=c, ms=3.5, clip_on=False, zorder=4)
        else:
            ax.plot(v, y + DY, "o", color=c, ms=3.6, mec="white", mew=0.5, zorder=4)
            if g is not None:
                ax.errorbar(g, y - DY, xerr=e, fmt="s", mfc="white", mec=c, ecolor=c, ms=3.2, mew=0.8, lw=0.7, capsize=0,
                            zorder=5)
        y -= 1
    ax.axvline(0, color=COL["black"], lw=0.5, zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    for t, col in zip(ax.get_yticklabels(), colours):
        t.set_color(col)
    ax.tick_params(axis="y", which="both", length=0, right=False)
    ax.set(xlim=xlim, ylim=(y + 0.4, 0.6), xlabel=r"$B/|E_{\rm thr}|$ (\%)")


fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw={"wspace": 0.62, "width_ratios": [1, 1]})
draw(ax[0], D["dibaryons"], (-0.3, 1.6))
draw(ax[1], D["multi"], (-0.3, 0.3))
ax[1].set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
ax[0].plot([], [], "o", color=COL["grey"], ms=3.6, mec="white", mew=0.5, label="variational")
ax[0].errorbar([], [], xerr=[], fmt="s", mfc="white", mec=COL["grey"], ecolor=COL["grey"], ms=3.2, mew=0.8, lw=0.7,
               label="GFMC")
ax[0].legend(loc="lower right", handletextpad=0.3, borderaxespad=0.3)
panel(ax[0], "(a)", "tr")
panel(ax[1], "(b)", "tr")
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
