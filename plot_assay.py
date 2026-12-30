"""Publication supplement for the four-hour design and donor precision."""
import json

import numpy as np
import pandas as pd

from assay_resolution import four_hour_change
from design_assay import LAB
from plot_publication import plt, save, label, BLUE, TEAL, INK, GOLD, MUTED, W
from src.priors import SPEC
from src.publication_model import model


def figure():
    p = model()
    settings = json.loads((LAB/"criteria.json").read_text(encoding="utf-8"))
    grid = pd.read_csv(LAB/"joint_precision.csv")
    target = settings["reference_free_umol_L"]
    # Use both pools to show the larger of the two responses as an upper envelope.
    inputs = pd.DataFrame([
        dict(K=p["rbc.K"], emax=p["mem.emax"], ec50=p["mem.ec50"]),
        dict(K=SPEC["rbc.K"][2], emax=SPEC["mem.emax"][2], ec50=SPEC["mem.ec50"][1]),
    ])
    conc = np.unique(np.r_[np.geomspace(.005, 5., 96), target])
    curves = 100 * np.array([four_hour_change(p, inputs, z, hours=settings["time_h"]) for z in conc])
    typical = curves[:, 0, 0]
    upper = curves[:, 1, :].max(axis=1)
    fig = plt.figure(figsize=(W, 3.64))
    label(fig, .014, .937, "A   Four-hour signal relative to vehicle")
    label(fig, .513, .937, "B   Coverage and precision together")
    ax = fig.add_axes([.092, .164, .374, .625])
    ax.grid(axis="y")
    ax.set(xscale="log", xlim=(.005, 5.), ylim=(-.4, 16.5), yticks=[0, 4, 8, 12, 16],
           ylabel="Fall in phospho-Band 3 (%)", xlabel="Free imatinib (µmol/L)")
    ax.set_xticks([.005, .04, .1, .5, 1., 5.], labels=["0.005","0.04","0.1","0.5","1","5"])
    ax.minorticks_off()
    ax.axhline(100*settings["min_inhibition"], color=GOLD, linestyle="--", lw=1.3)
    ax.text(.0057, 10.45, "10% margin", color=GOLD, fontsize=8.2)
    ax.axvline(target, color=MUTED, ls=":", lw=1.)
    for line, c, tag, offset in [(upper, TEAL, "Model maximum", .92),
                                  (typical, BLUE, "Reference", .96)]:
        mid = line[conc == target].item()
        ax.plot(conc, line, lw=1.65, color=c, ls="-" if c == BLUE else "-.", label=tag)
        ax.scatter([target], [mid], color=c, edgecolor="white", lw=.55, s=32, zorder=5)
        ax.text(.034 if c == TEAL else .048, mid+offset/2, f"{mid:.2f}%", fontsize=8.3,
                color=c, weight="bold", ha="right" if c == TEAL else "left")
    ax.legend(loc="lower left", bbox_to_anchor=(-.04, 1.), ncol=2, handlelength=1.7,
              fontsize=8.05, columnspacing=.9, borderaxespad=0.)
    bx = fig.add_axes([.603, .164, .371, .625])
    bx.grid(axis="y")
    bx.set(xlim=(6, 40), ylim=(0, 103), xticks=[8, 15, 20, 25, 30, 35, 40],
           yticks=[0, 20, 40, 60, 80, 100], ylabel="Probability of meeting both (%)",
           xlabel="Enrolled donors")
    bx.axhline(80., lw=1., ls=":", color=INK)
    for u, c, line in [(.75, GOLD, "--"), (.85, BLUE, "-"), (.95, TEAL, "-.")]:
        t = grid[(grid.paired_sd == .20) & (grid.usability == u) & (grid.enrolled <= 40)]
        y = t.probability_coverage_and_width * 100
        bx.plot(t.enrolled, y, label=f"{u:.0%}", color=c, lw=1.6, ls=line)
        if u == .85:
            for n, off, text_y in [(8, -1.3, 18.), (30, -.65, 58.)]:
                z = float(y[t.enrolled == n].item())
                bx.scatter([n], [z], color=c, edgecolor="white", lw=.6, s=33, zorder=5)
                if n == 30:
                    bx.plot([n, n+.5], [z-1, 64], color=c, lw=.7)
                else:
                    bx.plot([n, n], [z+1, 16], color=c, lw=.7)
                bx.text(n+off, text_y, f"{z:.1f}%", color=c, weight="bold", fontsize=8.2)
    bx.legend(loc="lower left", bbox_to_anchor=(-.035, 1.), ncol=3, handlelength=1.6, columnspacing=1.,
              fontsize=8.05, borderaxespad=0.)
    return fig


if __name__ == "__main__":
    save(figure(), "S1")
